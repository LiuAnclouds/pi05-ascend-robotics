from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path

import numpy as np

from pi05_ascend import __version__
from pi05_ascend.constants import DEFAULT_CONFIG
from pi05_ascend.config import RuntimeConfig
from pi05_ascend.logger import configure_logging, setup_logger

_logger = setup_logger(__name__)

_RUNTIME_MODULES = ("numpy", "yaml", "PIL", "cv2", "sentencepiece", "acl", "rclpy")


def build_parser() -> argparse.ArgumentParser:
    """Create the primary pi05-ascend CLI parser with minimal focused flags."""
    parser = argparse.ArgumentParser(
        prog="pi05-ascend",
        description="Pi0.5 Ascend 310P1 NPU runtime inspection and offline NPU smoke verification.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help="Path to grouped runtime YAML configuration.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Validate configuration schema, asset files, and runtime packages without opening NPU or CAN.",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Load dual OM models on Ascend NPU and run dummy inference (never opens CAN or cameras).",
    )
    parser.add_argument("--debug", action="store_true", help="Enable verbose DEBUG terminal logging.")
    parser.add_argument("--no-color", action="store_true", help="Disable ANSI colors in terminal logs.")
    parser.add_argument("--version", action="version", version=f"pi05-ascend {__version__}")
    return parser


def _format_size(path: Path) -> str:
    size = path.stat().st_size
    if size >= 1024**3:
        return f"{size / (1024**3):.2f} GiB"
    if size >= 1024**2:
        return f"{size / (1024**2):.1f} MiB"
    return f"{size / 1024.0:.1f} KiB"


def _probe_modules() -> tuple[list[str], list[str]]:
    available, missing = [], []
    for module_name in _RUNTIME_MODULES:
        try:
            importlib.import_module(module_name)
        except ModuleNotFoundError:
            missing.append(module_name)
        else:
            available.append(module_name)
    return available, missing


def _load_validated_config(config_path: Path, *, debug: bool, no_color: bool) -> RuntimeConfig:
    cfg = RuntimeConfig.from_yaml(config_path)
    level = "DEBUG" if debug else cfg.logging.level
    configure_logging(level, use_color=False if no_color else None)
    # 先校验全部配置区块，避免缺陷参数在后续执行阶段才暴露
    _ = (
        cfg.logging,
        cfg.camera,
        cfg.model,
        cfg.inference,
        cfg.robot,
        cfg.execution,
        cfg.serial,
        cfg.rtc,
        cfg.topics,
    )
    return cfg


def run_check(cfg: RuntimeConfig) -> int:
    """Validate configuration, inspect asset files, and report installed dependencies."""
    _logger.info(
        "Config verified | path=%s mode=%s robot.enabled=%s log_level=%s",
        cfg.path,
        cfg.execution.mode,
        str(cfg.robot.enabled).lower(),
        cfg.logging.level,
    )
    asset_entries = [
        ("part1_om", cfg.model.part1_om),
        ("part2_om", cfg.model.part2_om),
        ("tokenizer", cfg.model.tokenizer),
        ("stats", cfg.model.stats),
    ]
    missing_assets = []
    for name, asset in asset_entries:
        if asset.is_file():
            _logger.info("Asset ready | %-10s %s (%s)", name, asset, _format_size(asset))
        else:
            missing_assets.append(name)
            _logger.warning("Asset missing | %-10s %s", name, asset)

    if cfg.model.stats.is_file():
        payload = json.loads(cfg.model.stats.read_text(encoding="utf-8"))
        if "norm_stats" not in payload:
            raise ValueError(f"Missing 'norm_stats' key in stats JSON: {cfg.model.stats}")
        _logger.debug("Normalization quantiles verified in %s", cfg.model.stats)

    if cfg.execution.mode == "rtc":
        rtc_dir = cfg.rtc.guidance.model_directory
        if rtc_dir.is_dir():
            _logger.info("RTC guidance dir ready | %s", rtc_dir)
        else:
            _logger.warning("RTC guidance dir missing | %s", rtc_dir)

    available, missing = _probe_modules()
    _logger.info("Runtime modules | present=[%s] optional_absent=[%s]", ", ".join(available), ", ".join(missing))
    if missing_assets:
        _logger.warning(
            "Config valid; NPU inference NOT ready (missing: %s) | run pi05-download-models or export OM first",
            ", ".join(missing_assets),
        )
    else:
        _logger.info(
            "Config valid; NPU inference ready | next: ros2 launch pi05_inference inference.launch.py config:=%s",
            cfg.path,
        )
    return 0


def run_smoke_test(cfg: RuntimeConfig) -> int:
    """Load dual OM models on Ascend NPU and execute one dummy warmup + timed inference."""
    from pi05_ascend.backends.om_policy import OMPolicy
    from pi05_ascend.observation.observation_builder import InputPreprocessor

    required_files = (
        ("part1_om", cfg.model.part1_om),
        ("part2_om", cfg.model.part2_om),
        ("tokenizer", cfg.model.tokenizer),
        ("stats", cfg.model.stats),
    )
    for name, path in required_files:
        if not path.is_file():
            _logger.error("Missing required asset for --smoke-test (%s): %s", name, path)
            return 1

    _logger.info(
        "Starting NPU smoke test | mode=%s device_euler=%s robot.enabled=%s (CAN closed)",
        cfg.execution.mode,
        cfg.execution.mode == "serial",
        str(cfg.robot.enabled).lower(),
    )
    preprocessor = None
    policy = None
    try:
        preprocessor = InputPreprocessor(cfg.model.tokenizer, cfg.model.stats)
        policy = OMPolicy(
            root=cfg.project_root,
            part1_om=cfg.model.part1_om,
            part2_om=cfg.model.part2_om,
            action_q01=preprocessor.action_q01.tolist(),
            action_q99=preprocessor.action_q99.tolist(),
            seed=cfg.inference.seed,
            device_euler=(cfg.execution.mode == "serial"),
        )
        preprocessor.configure_model_inputs(policy.metadata["inputs"][0])
        _logger.info(
            "OM pair loaded | euler=%s prefix_inputs=%d",
            policy.metadata.get("euler_dtype", "unknown"),
            len(policy.metadata["inputs"][0]),
        )

        dummy_front = np.zeros((cfg.camera.height, cfg.camera.width, 3), dtype=np.uint8)
        dummy_wrist = np.zeros((cfg.camera.height, cfg.camera.width, 3), dtype=np.uint8)
        dummy_state = np.zeros(7, dtype=np.float32)
        inputs = preprocessor.make_inputs(dummy_front, dummy_wrist, dummy_state, "pick up the block")
        payload = {"inputs": inputs, "state": dummy_state}

        _ = policy.predict(payload)
        result = policy.predict(payload)
        targets = np.asarray(result["targets"])
        is_finite = bool(np.isfinite(targets).all())
        _logger.info(
            "NPU smoke test passed | prefix=%.2fms total=%.2fms shape=%s finite=%s",
            float(result["prefix_ms"]),
            float(result["inference_ms"]),
            tuple(targets.shape),
            is_finite,
        )
        _logger.debug("Sample first target point: %s", np.round(targets[0], 3).tolist())
        return 0 if is_finite and tuple(targets.shape) == (50, 7) else 1
    finally:
        if policy is not None:
            policy.close()
        if preprocessor is not None:
            preprocessor.close()


def main(argv: list[str] | None = None) -> int:
    """Execute the pi05-ascend CLI entry point."""
    parser = build_parser()
    args = parser.parse_args(argv)
    configure_logging("DEBUG" if args.debug else "INFO", use_color=False if args.no_color else None)
    try:
        cfg = _load_validated_config(args.config, debug=args.debug, no_color=args.no_color)
        if args.smoke_test:
            return run_smoke_test(cfg)
        return run_check(cfg)
    except (ValueError, FileNotFoundError, RuntimeError, OSError, json.JSONDecodeError) as error:
        _logger.error("%s", error)
        return 1


if __name__ == "__main__":
    sys.exit(main())
