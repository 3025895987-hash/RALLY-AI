import copy
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from .terminal_bounce import recover


class Clip:
    def __init__(self, ys):
        self.ys = ys
        self.index = 0

    def set(self, _, index):
        self.index = index
        return True

    def isOpened(self):
        return True

    def get(self, _):
        return 25

    def read(self):
        i = self.index
        if i >= len(self.ys):
            return False, None
        self.index += 1
        img = np.zeros((360, 640, 3), np.uint8)
        if self.ys[i] is not None:
            cv2.circle(img, (300-5*i, self.ys[i]), 2, (255, 255, 255), -1)
        return True, img

    def release(self):
        pass


class TerminalBounceTest(unittest.TestCase):
    def setUp(self):
        self.ys = [240, 198, 166, 138, 121, 106, 94, 86, 81, 78, 77, 77,
                   78, 80, 83, 87, 92, 98, 104, 99, 95, 91, 87, 84, 83]
        path = [[300-5*i, y] if i < 8 else None for i, y in enumerate(self.ys)]
        hit = dict(id='stroke', kind='hit', side='near', time_s=0, frame=0, image_xy=path[0])
        self.r = dict(fps=25, duration=1, calibration='manual', positions=path, events=[hit],
                      corners=[[220, 100], [420, 100], [470, 280], [170, 280]])

    def test_visible_rebound_outside_sideline(self):
        original = copy.deepcopy(self.r)
        with patch('cv2.VideoCapture', return_value=Clip(self.ys)):
            result = recover(self.r, 'synthetic')
            self.assertIs(recover(result, 'synthetic'), result)
        self.assertEqual(self.r, original)
        drop = result['events'][-1]
        self.assertEqual(drop['frame'], 18)
        self.assertEqual(drop['shot_id'], 'stroke')
        self.assertTrue(drop['estimated'])
        self.assertLess(drop['court_uv'][0], 0)

    def test_no_bounce_or_missing_turn(self):
        for ys in [self.ys[:19], self.ys[:16]+[None]*4+self.ys[20:], self.ys[:18]+[105, 109, 115, 121]]:
            with patch('cv2.VideoCapture', return_value=Clip(ys)):
                self.assertIs(recover(self.r, 'synthetic'), self.r)

    def test_no_probe_for_reviewed_or_ambiguous_contact(self):
        shot = self.r['events'][0]
        for change in [dict(edits=[dict(id='stroke')]), dict(calibration='estimated'),
                       dict(events=[dict(shot, side='far')]),
                       dict(events=[shot, dict(shot, id='reply', frame=23, time_s=.92)])]:
            report = dict(self.r, **change)
            with patch('cv2.VideoCapture') as open_video:
                self.assertIs(recover(report, 'synthetic'), report)
                open_video.assert_not_called()

    def test_side_correction_requires_previous_bounce_and_racket(self):
        # Slide the contact forward to allow a preceding near-side bounce.
        report = copy.deepcopy(self.r)
        hit = report["events"][0]
        hit.update(side="far", frame=3, time_s=.12, stroke="forehand")
        report["positions"] = [None] * 3 + [
            [xy[0] - 15, xy[1]] if xy else None for xy in report["positions"]]
        hit["image_xy"] = report["positions"][3]
        report["duration"] = len(report["positions"]) / report["fps"]
        report["events"].insert(0, dict(id="previous", kind="bounce", time_s=0, frame=0,
                                        court_uv=[.55, .92]))
        tracks = [{} for _ in report["positions"]]
        tracks[3] = {"near": [300, 220, 45, 90, .5, .92]}
        with patch("cv2.VideoCapture") as capture:
            self.assertIs(recover(report, "synthetic", tracks=tracks), report)
            capture.assert_not_called()
        report["racket_frames"] = {"3": [[hit["image_xy"]] * 5]}
        with patch("cv2.VideoCapture", return_value=Clip([None] * 3 + self.ys)):
            result = recover(report, "synthetic", tracks=tracks)
        corrected, drop = result["events"][1:]
        self.assertEqual(corrected["side"], "near")
        self.assertEqual(corrected["hit_uv"], [.5, .92])
        self.assertNotIn("stroke", corrected)
        self.assertEqual(drop["shot_id"], hit["id"])
        self.assertTrue(drop["estimated"])
        self.assertEqual(hit["side"], "far")
