# Changelog

## v0.3.0

### Architecture & Packaging
- Consolidated core runtime, trajectory control, ACL backend, quantization tools, and CLI under a standard `src/pi05_ascend/` Python package.
- Moved ROS2 interface definitions and ROS2 Humble wrapper nodes cleanly into `ros2/pi05_interfaces/` and `ros2/pi05_inference/`.
- Removed redundant `include/` splits, `sys.path.insert` hacks, `activate_can.sh`, `setup_env.sh`, and `docs/` sprawl.
- Added unified `pi05-ascend` (`python -m pi05_ascend`) CLI with `--check`, `--smoke-test`, `--debug`, `--no-color`, and `--version`.

### Logging, Configuration & Fixes
- Added standardized single-line English `stderr` leveled logging (`HH:MM:SS | LEVEL | module | message`) with `NO_COLOR` and TTY detection.
- Reduced ROS2 inference and robot dispatch telemetry at `INFO` to compact single-line English summaries, moving joint tables to `DEBUG`.
- Grouped runtime settings in `config/config.yaml` with built-in ROS2 topic, joint name, and service defaults in `pi05_ascend.config`.
- Fixed undefined `feedback` variable in `send_motion_timeline` sample logging inside `pi05_ascend.motion.piper_controller`.

## v0.2.0

- Initial release with dual-model Ascend 310P1 OM quantization (`ACT-W16A16` / `FULL-W8A8`), CANN custom C++ operators, and ROS2 Humble serial + RTC execution.
