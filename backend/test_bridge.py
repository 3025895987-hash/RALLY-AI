"""Court integration checks independent of TrackNet and the court detector."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from backend import adapter, bridge


class CourtIntegration(unittest.TestCase):
    def test_manual_corners_skip_fitting(self):
        module = Mock()
        with patch.dict(sys.modules, {"backend.court": module}):
            self.assertEqual(bridge._calibrate(adapter._DEFAULT, [], 30), (adapter._DEFAULT, {}, False))
        module.estimate.assert_not_called()

    def test_unrecognised_court_retains_template(self):
        module = Mock()
        module.estimate.return_value = None
        with patch.dict(sys.modules, {"backend.court": module}):
            result = bridge._calibrate({"fallback": adapter._DEFAULT}, [], 30)
        self.assertEqual(result, (adapter._DEFAULT, {}, False))

    def test_uncalibrated_court_does_not_publish_unscaled_distances(self):
        rc = Mock()
        rc.clean.return_value = (None, np.zeros((30, 2)))
        rc.detect_events.return_value = [{"kind": "hit", "frame": 15, "side": "near"}]
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            np.save(work / "frames.npy", np.zeros((30, 1, 1, 3), dtype=np.uint8))
            (work / "frames.json").write_text(json.dumps({"fps": 30}))
            (work / "track.json").write_text("[]")
            (work / "corners.json").write_text(json.dumps({"fallback": adapter._DEFAULT}))
            with (patch.dict(sys.modules, {"rally_check": rc}),
                  patch("backend.movement.measure") as measure,
                  patch("backend.court.estimate", new=lambda *args: None),
                  patch.object(bridge, "thumbnails", new=lambda *args: 15)):
                bridge.events(work)
            rc.reset_mock()
            measure.assert_not_called()
            result = json.loads((work / "result.json").read_text())
            self.assertNotIn("distance", result)
            self.assertNotIn("active_seconds", result)

    def test_moving_court_at_hit_bounce_and_cover(self):
        # The camera moves right three pixels per frame. Both turns at 5
        # and 15 are at (320, 210), but only the first is beside a player.
        by_frame = {str(i): [[x + 3 * i, y] for x, y in
                             [(100, 100), (500, 100), (500, 300), (100, 300)]]
                    for i in range(21)}
        module = Mock()
        module.estimate = lambda frames, fps: {"corners": by_frame["0"], "frames": by_frame}
        with patch.object(sys, "path", [str(adapter.MODELS), *sys.path]):
            import rally_check as rc

        seen = []

        def players(net, frame, plane):
            i = int(frame[0, 0, 0])
            seen.append(i)
            u, v = rc.court((320, 210), plane)
            self.assertAlmostEqual(u, (220 - 3 * i) / 400)
            self.assertAlmostEqual(v, 0.55)
            return [(320, 210, 40, 70, .9)] if i == 5 else []

        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            np.save(work / "frames.npy", np.arange(21, dtype=np.uint8).reshape(21, 1, 1, 1))
            (work / "frames.json").write_text(json.dumps({"fps": 10}))
            (work / "corners.json").write_text(json.dumps({"fallback": adapter._DEFAULT}))
            track = [[320, 210 - 15 * abs(i % 10 - 5)] for i in range(21)]
            (work / "track.json").write_text(json.dumps(track))
            with (patch.dict(sys.modules, {"backend.court": module}),
                  patch.object(cv2.dnn, "readNetFromONNX"),
                  patch.object(rc, "person_net"),
                  patch.object(rc, "people", players),
                  patch("backend.movement.measure", return_value={
                      "distance": {"near": 1.2}, "tracked_seconds": {"near": 2},
                      "active_seconds": {"near": 1.9}}) as measure,
                  patch.object(cv2, "VideoCapture") as capture,
                  patch.object(bridge, "_save_image", return_value=True)):
                capture.return_value.read.return_value = True, np.full((360, 640, 3), 5, np.uint8)
                bridge.events(work)
            result = json.loads((work / "result.json").read_text())
            self.assertEqual(measure.call_args.args[3], by_frame)
            self.assertEqual(measure.call_args.kwargs["hits"], result["events"])
            measure.reset_mock()  # Release the mapped video before Windows removes it.
        self.assertEqual(seen, [5, 10, 15, 5])
        self.assertEqual(result["distance"], {"near": 1.2})
        self.assertEqual(result["tracked_seconds"], {"near": 2})
        self.assertEqual(result["active_seconds"], {"near": 1.9})
        self.assertEqual(result["calibration"], "auto")
        self.assertEqual(result["cover_frame"], 5)
        self.assertEqual(result["corners"], by_frame["5"])
        self.assertEqual(result["court_frames"], {i: by_frame[i] for i in ("0", "5", "15", "20")})
        hit, bounce = result["events"]
        self.assertEqual((hit["frame"], hit["side"]), (5, "near"))
        self.assertEqual((bounce["frame"], bounce["court_uv"]), (15, [.4375, .55]))
