from __future__ import annotations

import io
import logging
import os
import sys
import unittest
from contextlib import redirect_stderr
from unittest.mock import patch

from pi05_ascend.logger import configure_logging, normalize_level, setup_logger


class LoggerTests(unittest.TestCase):
    """Verify aligned English stderr logging, ANSI gating, and safe exception formatting."""

    def tearDown(self) -> None:
        configure_logging("INFO", use_color=None)

    def test_level_normalization_rejects_booleans_and_unknown_names(self) -> None:
        self.assertEqual(normalize_level("debug"), logging.DEBUG)
        self.assertEqual(normalize_level(logging.WARNING), logging.WARNING)
        with self.assertRaises(ValueError):
            normalize_level("TRACE")
        with self.assertRaises(ValueError):
            normalize_level(True)

    def test_single_handler_format_and_no_color_env(self) -> None:
        buf = io.StringIO()
        with patch.dict(os.environ, {"NO_COLOR": "1"}, clear=False):
            with redirect_stderr(buf):
                logger = setup_logger("pi05_ascend.test_single", level="INFO")
                logger = setup_logger("pi05_ascend.test_single", level="INFO")
                self.assertEqual(len(logger.handlers), 1)
                logger.info("Pipeline ready | pts=%d", 50)
                logger.debug("Should be hidden at INFO")
        output = buf.getvalue()
        self.assertIn("| INFO     | test_single    | Pipeline ready | pts=50", output)
        self.assertNotIn("Should be hidden", output)
        self.assertNotIn("\033[", output)

    def test_ansi_colors_emitted_when_forced_and_exception_preserves_record(self) -> None:
        buf = io.StringIO()
        with redirect_stderr(buf):
            logger = setup_logger("pi05_ascend.test_color", level="DEBUG", use_color=True)
            try:
                raise RuntimeError("boom")
            except RuntimeError:
                logger.exception("Failure caught")
        output = buf.getvalue()
        self.assertIn("\033[31mERROR   \033[0m", output)
        self.assertIn("RuntimeError: boom", output)

    def test_non_tty_stream_disables_color_by_default(self) -> None:
        buf = io.StringIO()
        clean_env = {k: v for k, v in os.environ.items() if k not in ("NO_COLOR", "FORCE_COLOR")}
        with patch.dict(os.environ, clean_env, clear=True):
            with redirect_stderr(buf):
                logger = setup_logger("pi05_ascend.test_nontty", level="INFO", use_color=None)
                logger.warning("Check stderr parity")
        self.assertFalse(buf.isatty())
        self.assertNotIn("\033[", buf.getvalue())
        self.assertIn("| WARNING  | test_nontty    | Check stderr parity", buf.getvalue())

    def test_telemetry_and_cli_exports_import_cleanly(self) -> None:
        import pi05_ascend.cli as cli
        from pi05_ascend.telemetry import (
            RunReport,
            format_chunk_summary,
            format_joint_debug,
            format_prediction_summary,
            format_rtc_update,
        )

        self.assertTrue(callable(cli.main))
        self.assertIsNotNone(RunReport)
        line = format_prediction_summary(
            prediction_id=1,
            mode="serial",
            horizon=50,
            camera_to_model_ms=5.0,
            preprocess_ms=3.0,
            inference_ms=189.9,
            publish_ms=198.0,
        )
        self.assertIn("Prediction #0001", line)
        self.assertIn("Chunk #0002", format_chunk_summary(
            chunk_id=2,
            points_sent=50,
            expected_points=50,
            elapsed_ms=830.0,
            command_hz=60.0,
            max_interval_ms=17.0,
            max_adjustment_deg=0.3,
            max_joint_step_deg=1.2,
            jitter_flattened=1,
        ))
        self.assertIn("RTC queue updated", format_rtc_update({
            "received_tick": 30,
            "observation_tick": 25,
            "skipped_points": 5,
            "installed_points": 45,
            "overlap_at_switch": 20,
            "latency_ms": 50.0,
        }))
        self.assertIn("J1", format_joint_debug([("test", [0.0] * 7)]))


if __name__ == "__main__":
    unittest.main()
