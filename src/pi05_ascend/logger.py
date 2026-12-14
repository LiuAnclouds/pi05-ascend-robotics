from __future__ import annotations

import logging
import os
import sys

VALID_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")

_COLORS = {
    "DEBUG": "\033[36m",
    "INFO": "\033[32m",
    "WARNING": "\033[33m",
    "ERROR": "\033[31m",
    "CRITICAL": "\033[1;31m",
}
_RESET = "\033[0m"
_DIM = "\033[2m"

_CONFIGURED_LOGGERS: dict[str, logging.Logger] = {}
_COLOR_OVERRIDE: bool | None = None


def _initial_level() -> int:
    raw = os.environ.get("PI05_LOG_LEVEL", "").strip().upper()
    if raw in VALID_LEVELS:
        return getattr(logging, raw)
    return logging.INFO


_CURRENT_LEVEL = _initial_level()


def normalize_level(level: str | int) -> int:
    """Validate and convert a log level name or integer into logging constant."""
    if isinstance(level, bool):
        raise ValueError("Invalid log level: boolean is not allowed")
    if isinstance(level, int):
        if level not in (logging.DEBUG, logging.INFO, logging.WARNING, logging.ERROR, logging.CRITICAL):
            raise ValueError(f"Unsupported integer log level: {level}")
        return level
    normalized = str(level).strip().upper()
    if normalized not in VALID_LEVELS:
        raise ValueError(f"logging.level must be one of {VALID_LEVELS}, got {level!r}")
    return getattr(logging, normalized)


def should_use_color(stream=None, *, force: bool | None = None) -> bool:
    """Decide whether ANSI color sequences should be emitted on stderr."""
    if force is not None:
        return force
    if _COLOR_OVERRIDE is not None:
        return _COLOR_OVERRIDE
    if "NO_COLOR" in os.environ or os.environ.get("PI05_LOG_COLOR") == "0":
        return False
    if "FORCE_COLOR" in os.environ:
        return True
    target = sys.stderr if stream is None else stream
    if not hasattr(target, "isatty") or not target.isatty():
        return False
    return os.environ.get("TERM", "").lower() != "dumb"


class _StderrStreamHandler(logging.StreamHandler):
    """StreamHandler bound dynamically to current sys.stderr for test capture parity."""

    def __init__(self) -> None:
        super().__init__(sys.stderr)

    @property
    def stream(self):  # type: ignore[override]
        return sys.stderr

    @stream.setter
    def stream(self, _value) -> None:
        pass


class _ColorFormatter(logging.Formatter):
    """Single-line aligned English log formatter with safe ANSI color handling."""

    def __init__(self, use_color: bool) -> None:
        super().__init__(datefmt="%H:%M:%S")
        self.use_color = use_color

    def format(self, record: logging.LogRecord) -> str:
        timestamp = self.formatTime(record, self.datefmt)
        level = f"{record.levelname:<8}"
        module = record.name.split(".")[-1][:14].ljust(14)
        message = record.getMessage()

        if self.use_color:
            color = _COLORS.get(record.levelname, "")
            header = f"{_DIM}{timestamp}{_RESET} | {color}{level}{_RESET} | {module} | {message}"
        else:
            header = f"{timestamp} | {level} | {module} | {message}"

        parts = [header]
        # 使用局部副本格式化异常，避免污染共享 LogRecord 的缓存字段
        if record.exc_info:
            parts.append(self.formatException(record.exc_info))
        if record.stack_info:
            parts.append(self.formatStack(record.stack_info))
        return "\n".join(parts)


def setup_logger(
    name: str = "pi05_ascend",
    level: str | int | None = None,
    use_color: bool | None = None,
) -> logging.Logger:
    """Create or reconfigure an aligned stderr logger without duplicate handlers."""
    resolved_level = _CURRENT_LEVEL if level is None else normalize_level(level)
    resolved_color = should_use_color(sys.stderr, force=use_color)

    logger = logging.getLogger(name)
    logger.setLevel(resolved_level)
    logger.propagate = False

    handler = next((h for h in logger.handlers if getattr(h, "_pi05_handler", False)), None)
    if handler is None:
        logger.handlers.clear()
        handler = _StderrStreamHandler()
        handler._pi05_handler = True  # type: ignore[attr-defined]
        logger.addHandler(handler)

    handler.setLevel(resolved_level)
    handler.setFormatter(_ColorFormatter(resolved_color))
    _CONFIGURED_LOGGERS[name] = logger
    return logger


def configure_logging(level: str | int = "INFO", use_color: bool | None = None) -> None:
    """Update log level and color policy across package loggers and spawned child processes."""
    global _CURRENT_LEVEL, _COLOR_OVERRIDE
    _CURRENT_LEVEL = normalize_level(level)
    _COLOR_OVERRIDE = use_color
    os.environ["PI05_LOG_LEVEL"] = logging.getLevelName(_CURRENT_LEVEL)
    if use_color is False:
        os.environ["PI05_LOG_COLOR"] = "0"
    elif use_color is None:
        os.environ.pop("PI05_LOG_COLOR", None)
    resolved_color = should_use_color(sys.stderr, force=use_color)
    for logger in list(_CONFIGURED_LOGGERS.values()):
        logger.setLevel(_CURRENT_LEVEL)
        for handler in logger.handlers:
            if getattr(handler, "_pi05_handler", False):
                handler.setLevel(_CURRENT_LEVEL)
                handler.setFormatter(_ColorFormatter(resolved_color))
