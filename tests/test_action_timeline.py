from __future__ import annotations

import unittest

import numpy as np

from pi05_ascend.streaming.action_timeline import ActionTimeline, AuthorRTCTimeline


class ActionTimelineTests(unittest.TestCase):
    """Verify asynchronous action queue consumption, RTC replanning, and merge behavior."""

    def test_author_rtc_replan_and_merge(self) -> None:
        timeline = AuthorRTCTimeline(fps=100.0, horizon=50, initial_latency=0.2, replan_after=25)
        initial = np.full((50, 7), 1.0, dtype=np.float32)
        timeline.prime(initial)
        self.assertEqual(timeline.remaining, 50)

        for _ in range(25):
            cmd = timeline.consume()
            self.assertIsNotNone(cmd)
        self.assertTrue(timeline.should_request())

        state = np.zeros(7, dtype=np.float32)
        req = timeline.begin_request(state, captured_at=10.0)
        self.assertEqual(req.observation_tick, 25)
        self.assertEqual(len(req.old_targets), 25)

        for _ in range(5):
            pt, src = timeline.consume()
            self.assertEqual(src, 0)
            self.assertAlmostEqual(float(pt[0]), 1.0)

        new_targets = np.full((50, 7), 2.0, dtype=np.float32)
        result = timeline.merge(req, new_targets, received_at=10.05)
        self.assertTrue(result["accepted"])
        self.assertEqual(result["switch_tick"], 30)
        self.assertEqual(result["skipped_points"], 5)

        nxt, src_id = timeline.consume()
        self.assertEqual(src_id, req.request_id)
        self.assertAlmostEqual(float(nxt[0]), 2.0)

    def test_cancelled_request_does_not_overwrite_queue(self) -> None:
        timeline = ActionTimeline(fps=50.0, horizon=50, replan_after=25)
        timeline.prime(np.ones((50, 7), dtype=np.float32))
        for _ in range(30):
            timeline.consume()
        req = timeline.begin_request(np.zeros(7, dtype=np.float32), captured_at=1.0)
        self.assertTrue(timeline.cancel(req.request_id, req.generation))
        result = timeline.merge(req, np.zeros((50, 7), dtype=np.float32), received_at=1.1)
        self.assertFalse(result["accepted"])
        self.assertEqual(result["reason"], "not_pending")


if __name__ == "__main__":
    unittest.main()
