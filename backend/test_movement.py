"""Movement regressions with known ground truth and synthetic detector boxes."""
import sys
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from backend import movement


def _person(x, y, *, confidence=.8, shift=0):
    """Court metres to a detector box in a simple 640 x 360 camera."""
    return (200 + shift + x / 8.23 * 240, 80 + y / 23.77 * 200 - 20, 20, 40, confidence)


def _measure(boxes, fps, *, shift=None, hits=(), on_progress=None):
    # Only the person detector is mocked. The plane changes with the camera.
    def corners(dx):
        return [[200 + dx, 80], [440 + dx, 80], [440 + dx, 280], [200 + dx, 280]]

    def plane(dx):
        return cv2.getPerspectiveTransform(np.float32(corners(dx)),
                                           np.float32([[0, 0], [1, 0], [1, 1], [0, 1]]))

    def project(point, matrix):
        u, v, w = matrix @ [*point, 1.]
        return u / w, v / w

    moving = {str(i): corners(shift(i)) for i in range(len(boxes))} if shift else {}
    projection = (lambda i: plane(shift(i))) if shift else plane(0)
    rc = Mock()
    rc.court = project
    rc.people = lambda net, i, transform: boxes[i]
    with patch.dict(sys.modules, {"rally_check": rc}), patch.object(cv2.dnn, "readNetFromONNX"):
        return movement.measure(range(len(boxes)), fps, projection, moving,
                                hits=hits, on_progress=on_progress)


class Movement(unittest.TestCase):
    def test_two_sides_every_frame_and_last_frame(self):
        for fps in (5, 10, 30, 60, 120):
            with self.subTest(fps=fps):
                frames = 2 * fps + 1
                boxes = [[_person(4, 13 + 6 * i / fps), _person(4 * i / fps, 11)]
                         for i in range(frames)]
                progress = []
                result = _measure(boxes, fps, on_progress=progress.append)
                self.assertEqual(progress, list(range(1, frames + 1)))
                self.assertEqual(result["distance"], {"near": 12., "far": 8.})
                duration = round(frames / fps, 3)
                self.assertEqual(result["tracked_seconds"], {"near": duration, "far": duration})
                self.assertEqual(result["active_seconds"], result["tracked_seconds"])

    def test_pan_and_jitter_do_not_move_player(self):
        boxes = [[_person(4 + (-1) ** i * .08, 24, shift=2 * i)] for i in range(90)]
        result = _measure(boxes, 30, shift=lambda i: 2 * i)
        self.assertEqual(result["distance"], {"near": 0.})
        self.assertEqual(result["tracked_seconds"], {"near": 3.})
        self.assertEqual(result["active_seconds"], {"near": 0.})

    def test_jitter_at_low_frame_rates(self):
        for fps in (5, 10):
            boxes = [[_person(1 + .16 * (-1) ** i, 0)] for i in range(10 * fps)]
            result = _measure(boxes, fps)
            self.assertEqual(result["distance"], {"far": 0.})
            self.assertEqual(result["active_seconds"], {"far": 0.})

    def test_stationary_periods_around_a_short_run(self):
        boxes = [[_person(4 * max(0, min(1, i / 30 - 4)), 24)] for i in range(300)]
        result = _measure(boxes, 30)
        self.assertEqual(result["distance"], {"near": 4.})
        self.assertEqual(result["tracked_seconds"], {"near": 10.})
        self.assertAlmostEqual(result["active_seconds"]["near"], 2.5, delta=.2)

    def test_single_hit_counts_only_its_own_side_and_not_long_waits(self):
        boxes = [[_person(2, 24), _person(2, 0)]] * 300
        hits = [{"kind": "hit", "side": "far", "frame": 150},
                {"kind": "bounce", "frame": 30}, {"kind": "hit", "side": "far", "frame": 151}]
        result = _measure(boxes, 30, hits=hits)
        self.assertEqual(result["active_seconds"]["near"], 0)
        self.assertAlmostEqual(result["active_seconds"]["far"], 1.5, delta=.1)
        self.assertEqual(result["tracked_seconds"], {"near": 10., "far": 10.})

    def test_spectators_outlier_and_short_gap(self):
        clipped = (320, 340, 20, 40, .99)
        spectator = _person(-2, 24, confidence=.98)
        boxes = [[clipped, spectator, _person(2 + i / 15, 24)] for i in range(61)]
        boxes[10] = [clipped, _person(8, 24)]
        boxes[35:39] = [[], [], [], []]
        result = _measure(boxes, 30)
        self.assertEqual(result["distance"], {"near": 4.})
        self.assertEqual(result["tracked_seconds"], {"near": 2.033})

    def test_neither_cut_nor_long_gap_is_a_step(self):
        def shift(i):
            return 0 if i < 30 else 25

        boxes = [[_person(1, 0)]] * 30 + [[]] + [[_person(1.8, 0, shift=25)]] * 29
        boxes.extend([[]] * 30 + [[_person(8, 0, shift=25)]] * 30)
        result = _measure(boxes, 30, shift=shift)
        self.assertEqual(result["distance"], {"far": 0.})
        self.assertEqual(result["tracked_seconds"], {"far": 2.967})
        self.assertEqual(result["active_seconds"], {"far": 0.})

    def test_limited_tracking_and_no_data(self):
        boxes = [[_person(1, 24)]] * 45 + [[_person(1, 1)]] * 29 + [[]] * 26
        result = _measure(boxes, 25)
        self.assertEqual(result["tracked_seconds"], {"near": 1.8})
        self.assertEqual(result["distance"], {"near": 0.})
        for frames in ([[]] * 90, [[_person(1, 1)]] * 22 + [[]] * 28,
                       [[_person(1, 1)] if i % 3 == 0 else [] for i in range(90)]):
            self.assertEqual(_measure(frames, 30), {"distance": {}, "tracked_seconds": {}, "active_seconds": {}})

    def test_short_clip_and_slow_motion(self):
        self.assertEqual(_measure([[_person(1, 1)]] * 18, 30)["tracked_seconds"], {"far": .6})
        boxes = [[_person(i / 60, 18)] for i in range(241)]
        self.assertEqual(_measure(boxes, 30)["distance"], {"near": 4.})

    def test_fast_turn_counts_out_and_back(self):
        for fps in (10, 30, 60):
            with self.subTest(fps=fps):
                boxes = [[_person(4 * (1 - abs(1 - i / fps)), 24)] for i in range(2 * fps + 1)]
                result = _measure(boxes, fps)
                self.assertAlmostEqual(result["distance"]["near"], 8., delta=.8)
